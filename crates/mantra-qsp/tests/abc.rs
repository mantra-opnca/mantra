//! `mantra qsp abc` (issue #329, slice 5; `docs/qsp-sbi.md`): generation 0 of a fixed schedule is
//! rejection sampling from the prior on the keyed streams, replayed here with the draws written
//! out by hand and each proposal simulated by the package with its values written into the source;
//! generation 1's weights are the population Monte Carlo weights, recomputed here from generation
//! 0's particles; a quantile schedule accepts every simulated proposal at generation 0 and then
//! tightens; the report does not depend on the threads; and what the distance cannot score is
//! refused by name.

use mantra_engine::rng::KeyedRng;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::abc::{run, AbcReport, AbcRequest, AbcStatus};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::trajectories::simulate;
use mantra_qsp::QspMeasurements;
use mantra_types::math;
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);
const TIMES: [f64; 4] = [0.5, 2.0, 8.0, 40.0];
const SEED: u64 = 20261220;
const SCALE: f64 = 0.1;

fn fixture() -> Value {
    serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap()
}

fn package_with(values: &[(&str, f64)]) -> ModelPackage {
    let mut model = fixture();
    for (id, value) in values {
        let parameters = model["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap();
        let parameter = parameters.iter_mut().find(|p| p["id"] == *id).unwrap();
        parameter["value"] = json!(value);
    }
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
}

fn protocol() -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-abc",
        "context_of_use": {
            "question": "Which binding constants explain one system's complex?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "baseline",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [],
            "outputs": [{"endpoint": "COMPLEX", "times": TIMES}]
        }]
    }))
    .unwrap()
}

fn policy(threads: usize) -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

/// The complex at the declared times with KON and KOFF written into the package's source.
fn complex(kon: f64, koff: f64) -> Vec<f64> {
    let trajectories = simulate(
        &package_with(&[("KON", kon), ("KOFF", koff)]),
        &protocol(),
        None,
        &policy(1),
    )
    .unwrap();
    trajectories.experiments[0].endpoints[0].values.clone()
}

/// The system observed at KON 0.8 and KOFF 0.3, each value moved by a few percent.
fn measurements() -> QspMeasurements {
    let values = complex(0.8, 0.3);
    let rows: Vec<Value> = TIMES
        .iter()
        .zip(&values)
        .enumerate()
        .map(|(k, (t, v))| {
            json!({"experiment": "baseline", "endpoint": "COMPLEX", "time": t,
                   "record": {"kind": "observation", "value": v * (1.0 + 0.03 * f64::from(k as u8 % 2) - 0.015)}})
        })
        .collect();
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-measurements/v1alpha1",
        "protocol": "binding-abc",
        "rows": rows
    }))
    .unwrap()
}

fn request(schedule: Value, particles: usize, attempts: usize) -> AbcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-abc-request/v1alpha1",
        "axes": [
            {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
             "measure": {"kind": "uniform", "chart": "log"}},
            {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
             "measure": {"kind": "log_normal", "median": 0.2, "sd_log": 1.5}}
        ],
        "constraints": [{
            "id": "affinity",
            "expression": {"op": "divide",
                           "numerator": {"op": "fixed", "id": "KOFF"},
                           "denominator": {"op": "fixed", "id": "KON"}},
            "upper": 2.0
        }],
        "distance": {"kind": "scaled_euclidean", "scales": {"COMPLEX": SCALE}},
        "schedule": schedule,
        "kernel": {"kind": "gaussian", "covariance_scale": 2.0},
        "particles": particles,
        "max_attempts_per_particle": attempts,
        "levels": [0.05, 0.5, 0.95],
        "seed": SEED
    }))
    .unwrap()
}

fn abc(request: &AbcRequest, threads: usize) -> AbcReport {
    run(
        &package_with(&[]),
        &protocol(),
        &measurements(),
        request,
        &policy(threads),
    )
    .unwrap()
}

fn distance(simulated: &[f64], observed: &[f64]) -> f64 {
    simulated
        .iter()
        .zip(observed)
        .map(|(s, o)| ((s - o) / SCALE).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn observed() -> Vec<f64> {
    measurements()
        .rows
        .iter()
        .map(|r| match r.record {
            mantra_qsp::measurements::MeasuredRecord::Observation { value } => value,
            _ => unreachable!(),
        })
        .collect()
}

#[test]
fn generation_zero_is_rejection_from_the_prior_on_the_keyed_streams() {
    let epsilon = 7.0;
    let report = abc(
        &request(json!({"kind": "fixed", "tolerances": [epsilon]}), 12, 200),
        2,
    );
    assert_eq!(report.status, AbcStatus::Completed);
    assert_eq!(report.particles.len(), 12);
    let observed = observed();
    let (mut proposals, mut outside) = (0, 0);
    for (i, particle) in report.particles.iter().enumerate() {
        let mut attempt = 0;
        let (point, d) = loop {
            let mut rng = KeyedRng::new(
                SEED,
                Some("qsp_abc"),
                i,
                &format!("0/{attempt}"),
                "qsp_abc_particle",
            );
            attempt += 1;
            proposals += 1;
            let u = rng.sample_uniform();
            let kon = math::exp(math::ln(0.05) + u * (math::ln(5.0) - math::ln(0.05)));
            let koff = math::exp(math::ln(0.2) + 1.5 * rng.sample_standard_normal());
            if !(0.02..=2.0).contains(&koff) || koff / kon > 2.0 {
                outside += 1;
                continue;
            }
            let d = distance(&complex(kon, koff), &observed);
            if d <= epsilon {
                break ([kon, koff], d);
            }
        };
        assert_eq!(particle.point, point, "particle {i}");
        assert!((particle.distance - d).abs() <= 1e-6 * d, "particle {i}");
        assert!((particle.weight - 1.0 / 12.0).abs() < 1e-15);
    }
    let generation = &report.generations[0];
    assert_eq!(generation.proposals, proposals);
    assert_eq!(generation.outside_support, outside);
    assert_eq!(generation.simulated, proposals - outside);
    assert_eq!(report.simulations, proposals - outside);
    assert_eq!(report.final_tolerance, Some(epsilon));
}

/// `ln` of a bivariate normal density at `x` around `m` with covariance `s`, up to a constant.
fn log_gaussian(x: [f64; 2], m: [f64; 2], s: [[f64; 2]; 2]) -> f64 {
    let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
    let (a, b) = (x[0] - m[0], x[1] - m[1]);
    -0.5 * (s[1][1] * a * a - 2.0 * s[0][1] * a * b + s[0][0] * b * b) / det
}

#[test]
fn generation_one_carries_the_population_monte_carlo_weights() {
    let (e0, e1) = (7.0, 3.0);
    let n = 16;
    let first = abc(
        &request(json!({"kind": "fixed", "tolerances": [e0]}), n, 200),
        2,
    );
    let second = abc(
        &request(json!({"kind": "fixed", "tolerances": [e0, e1]}), n, 400),
        2,
    );
    assert_eq!(first.status, AbcStatus::Completed);
    assert_eq!(second.status, AbcStatus::Completed);
    // Generation 0 in the charts (both axes logged), each weight 1/n.
    let chart = |p: &[f64]| [math::ln(p[0]), math::ln(p[1])];
    let zero: Vec<[f64; 2]> = first.particles.iter().map(|p| chart(&p.point)).collect();
    let mean = [
        zero.iter().map(|c| c[0]).sum::<f64>() / n as f64,
        zero.iter().map(|c| c[1]).sum::<f64>() / n as f64,
    ];
    let mut covariance = [[0.0; 2]; 2];
    for c in &zero {
        for i in 0..2 {
            for j in 0..2 {
                covariance[i][j] += 2.0 * (c[i] - mean[i]) * (c[j] - mean[j]) / n as f64;
            }
        }
    }
    let unnormalized: Vec<f64> = second
        .particles
        .iter()
        .map(|p| {
            let x = chart(&p.point);
            let prior = math::exp(-0.5 * ((x[1] - math::ln(0.2)) / 1.5).powi(2));
            let kernel: f64 = zero
                .iter()
                .map(|c| math::exp(log_gaussian(x, *c, covariance)) / n as f64)
                .sum();
            prior / kernel
        })
        .collect();
    let total: f64 = unnormalized.iter().sum();
    for (p, w) in second.particles.iter().zip(&unnormalized) {
        assert!(
            (p.weight - w / total).abs() <= 1e-10 * (w / total),
            "{} against {}",
            p.weight,
            w / total
        );
        assert!(p.distance <= e1);
        assert!((0.02..=2.0).contains(&p.point[1]) && p.point[1] / p.point[0] <= 2.0);
    }
    let ess = second.generations[1].effective_sample_size.unwrap();
    let by_hand = 1.0
        / second
            .particles
            .iter()
            .map(|p| p.weight * p.weight)
            .sum::<f64>();
    assert!((ess - by_hand).abs() < 1e-9 * by_hand && ess <= n as f64);
}

#[test]
fn a_quantile_schedule_accepts_the_prior_then_tightens_and_the_threads_change_nothing() {
    let schedule = json!({"kind": "quantile", "alpha": 0.5, "generations": 4,
                          "final_tolerance": 0.2});
    let one = abc(&request(schedule.clone(), 20, 400), 1);
    let three = abc(&request(schedule, 20, 400), 3);
    assert_eq!(
        serde_json::to_vec(&one).unwrap(),
        serde_json::to_vec(&three).unwrap()
    );
    let g0 = &one.generations[0];
    assert_eq!(g0.tolerance, None);
    let failed: usize = g0.failed.values().sum();
    assert_eq!(g0.accepted + failed, g0.simulated);
    let tolerances: Vec<f64> = one.generations[1..]
        .iter()
        .map(|g| g.tolerance.unwrap())
        .collect();
    assert!(
        tolerances.windows(2).all(|w| w[1] <= w[0]),
        "{tolerances:?}"
    );
    assert!(tolerances.iter().all(|t| *t >= 0.2));
    // Each later tolerance is the weighted median of the generation before's distances, so
    // about half of each generation lies within the next one's.
    assert_eq!(one.particles.len(), 20);
    assert!((one.particles.iter().map(|p| p.weight).sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(one.summaries.len(), 2);
    assert_eq!(one.predictive_checks.len(), TIMES.len());
    for check in &one.predictive_checks {
        assert!(check.quantiles.windows(2).all(|w| w[0] <= w[1]));
    }
}

#[test]
fn a_particle_out_of_attempts_ends_the_run_at_its_generation() {
    let report = abc(
        &request(json!({"kind": "fixed", "tolerances": [7.0, 1e-6]}), 8, 3),
        2,
    );
    assert!(matches!(
        report.status,
        AbcStatus::AttemptsExhausted { generation: 1, particles_short } if particles_short > 0
    ));
    // The result is generation 0's.
    assert_eq!(report.final_tolerance, Some(7.0));
    assert_eq!(report.particles.len(), 8);
    assert!(!report.generations[1].completed);
}

#[test]
fn what_the_distance_cannot_score_is_refused_by_name() {
    let base = request(json!({"kind": "fixed", "tolerances": [1.0]}), 4, 10);
    let refused = |measurements: QspMeasurements, request: &AbcRequest| {
        run(
            &package_with(&[]),
            &protocol(),
            &measurements,
            request,
            &policy(1),
        )
        .unwrap_err()
        .to_string()
    };
    let mut censored = measurements();
    censored.rows[0].record =
        serde_json::from_value(json!({"kind": "censored_observation", "lloq": 0.1})).unwrap();
    assert!(refused(censored, &base).contains("censored"));
    let mut two = measurements();
    two.rows[1].replicate = Some("2".into());
    assert!(refused(two, &base).contains("one replicate"));
    let mut no_scale = base.clone();
    no_scale.distance =
        serde_json::from_value(json!({"kind": "scaled_euclidean", "scales": {"OTHER": 1.0}}))
            .unwrap();
    assert!(refused(measurements(), &no_scale).contains("no scale for endpoint `COMPLEX`"));
    let mut undeclared = measurements();
    undeclared.rows[0].time = 3.0;
    assert!(refused(undeclared, &base).contains("not a declared output"));
    let mut missing = measurements();
    missing.rows[0].record =
        serde_json::from_value(json!({"kind": "missing_observation"})).unwrap();
    let report = run(&package_with(&[]), &protocol(), &missing, &base, &policy(1)).unwrap();
    assert_eq!(report.scored_records, 3);
    assert_eq!(report.unscored_records["missing"], 1);
}

#[test]
fn a_proposal_whose_plan_cannot_be_built_is_counted_failed_and_never_accepted() {
    // A natural-chart axis straddling zero on a positive parameter: a proposal at or below zero
    // is inside the prior's support and has no plan, so it is a failed simulation by kind.
    let mut request = request(json!({"kind": "fixed", "tolerances": [1e9]}), 6, 400);
    request.axes[0] = serde_json::from_value(json!({"parameter": "KON", "unit": "L/(nmol.h)",
        "lower": -1.0, "upper": 1.0, "measure": {"kind": "uniform", "chart": "natural"}}))
    .unwrap();
    request.constraints.clear();
    let report = abc(&request, 1);
    let generation = &report.generations[0];
    let failed = generation.failed.get("solver_failed").copied().unwrap_or(0);
    assert!(failed > 0, "{generation:?}");
    assert_eq!(generation.accepted, 6);
    assert_eq!(
        generation.simulated,
        generation.proposals - generation.outside_support
    );
    // Every particle is a proposal that simulated: its KON is positive.
    assert!(report.particles.iter().all(|p| p.point[0] > 0.0));
}

#[test]
fn measurements_with_no_observed_record_are_refused() {
    let base = request(json!({"kind": "fixed", "tolerances": [1.0]}), 4, 10);
    let mut missing = measurements();
    for row in &mut missing.rows {
        row.record = serde_json::from_value(json!({"kind": "missing_observation"})).unwrap();
    }
    let error = run(&package_with(&[]), &protocol(), &missing, &base, &policy(1))
        .unwrap_err()
        .to_string();
    assert!(error.contains("no observed record to score"), "{error}");
}
