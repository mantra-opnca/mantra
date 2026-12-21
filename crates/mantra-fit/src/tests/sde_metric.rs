//! Issue #22, the owner's ruling "exact Kalman metric": the metric `rtr` assembles for a plan
//! with process noise, and the expected-information uncertainty operator's blocks, held to the
//! independent joint-Gaussian oracle `mantra_reference::sde` (the records' law from the process's
//! mean and covariance functions, never a filter) at fixed parameters, with and without a random
//! effect.
//!
//! The oracle's law is in `(ln KA, ln K, ln SW, ln SE)`, the coordinates the package's charts
//! give. With `K_i = K exp(ETA_K)` the random effect moves the law exactly as `ln K` does, so the
//! law at a subject's mode is the oracle's at `ln K + eta_hat`, and `J = dm/deta` is its `ln K`
//! column. The linearized marginal law `N(m, V)`, `V = S + J omega J'`, is then assembled from the
//! oracle's jets in `(ln KA, ln K, ln SW, ln SE, c)`, `c` Omega's log-Cholesky coordinate
//! (`omega = exp(2 c)`), with `dV/dc = 2 omega J J'` and every fixed and residual coordinate moving
//! `S` and `m` as the oracle says (a fixed effect's reach into `V` through `J` is not formed, as
//! the reduced information declares). Its Fisher information comes from the oracle's own
//! `evaluate`.

use crate::*;
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::sde_kalman::KalmanInformationRoute;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_reference::jet::Jet3;
use mantra_reference::sde::{evaluate, joint_gaussian, JointGaussianJets, LinearSdeJets};
use mantra_types::math::ln;
use serde_json::{json, Value};

const TIMES: [f64; 8] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 24.0];
const VALUES: [[f64; 8]; 3] = [
    [42.0, 61.0, 73.0, 70.0, 58.0, 41.0, 30.0, 9.5],
    [35.0, 55.0, 69.0, 72.0, 63.0, 50.0, 38.0, 16.0],
    [48.0, 66.0, 70.0, 61.0, 47.0, 30.0, 17.0, 3.1],
];
const DOSE: f64 = 100.0;
const POINT: [f64; 4] = [1.2, 0.15, 3.0, 2.0];
const OMEGA: f64 = 0.09;

fn times(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

fn parameter(id: &str, value: f64, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": role})
}

/// Oral one-compartment, process noise on the central amount, observed as the amount; `K`
/// carries a random effect when `random_effect` is set.
fn plan(random_effect: bool) -> ExecutableModelPlan {
    let k = if random_effect {
        times(
            json!({"op": "fixed", "id": "K"}),
            json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}),
        )
    } else {
        json!({"op": "fixed", "id": "K"})
    };
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let mut model = json!({
        "id": "oral-process-noise",
        "parameters": [
            parameter("KA", POINT[0], "structural"),
            parameter("K", POINT[1], "structural"),
            parameter("SW", POINT[2], "structural"),
            parameter("SE", POINT[3], "residual"),
        ],
        "random_effects": [],
        "individual_parameters": [
            {"id": "KA_i", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "KA"}},
            {"id": "K_i", "unit": {"symbol": "1"}, "expression": k},
            {"id": "SW_i", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "SW"}},
        ],
        "components": [{
            "kind": "generic_ode",
            "id": "PK",
            "compartments": ["Depot", "Central"],
            "derivatives": [
                {"op": "negate", "arg": times(individual("KA_i"), state("Depot"))},
                {"op": "subtract",
                 "left": times(individual("KA_i"), state("Depot")),
                 "right": times(individual("K_i"), state("Central"))},
            ],
            "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}},
            "process_noise": {"drivers": ["w"], "diffusion": {"Central": {"w": individual("SW_i")}}},
        }],
        "endpoints": [{
            "id": "DV",
            "component": "PK",
            "prediction": {"compartment": {"id": "Central"}},
            "likelihood": {"kind": "additive_normal", "sigma_add": "SE"},
        }],
    });
    if random_effect {
        model["random_effects"] =
            json!([{"id": "IIV", "effects": ["ETA_K"], "covariance": [[OMEGA]]}]);
    }
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model,
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    });
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    for (subject, values) in VALUES.iter().enumerate() {
        let id = format!("s{subject}");
        records.push(
            json!({"subject": id, "time": 0.0, "source_row": row, "kind": "dose",
            "administration": "extravascular", "amount": DOSE}),
        );
        row += 1;
        for (time, value) in TIMES.iter().zip(values) {
            records.push(json!({"subject": id, "time": time, "source_row": row,
                "kind": "observation", "value": value}));
            row += 1;
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document).unwrap()
}

/// The oracle's law of one subject's records at `(ln KA, ln K + eta, ln SW, ln SE)`.
fn oracle_law(eta: f64) -> JointGaussianJets {
    let point = [ln(POINT[0]), ln(POINT[1]) + eta, ln(POINT[2]), ln(POINT[3])];
    let m = point.len();
    let ka = Jet3::variable(m, 0, point[0]).exp();
    let k = Jet3::variable(m, 1, point[1]).exp();
    let sw = Jet3::variable(m, 2, point[2]).exp();
    let se = Jet3::variable(m, 3, point[3]).exp();
    let zero = || Jet3::constant(m, 0.0);
    let jets = LinearSdeJets {
        a: vec![vec![ka.neg(), zero()], vec![ka.clone(), k.neg()]],
        b: vec![zero(), zero()],
        q: vec![vec![zero(), zero()], vec![zero(), sw.mul(&sw)]],
        h: vec![0.0, 1.0],
        measurement_variance: se.mul(&se),
        m0: vec![Jet3::constant(m, DOSE), zero()],
        p0: vec![vec![zero(), zero()], vec![zero(), zero()]],
    };
    joint_gaussian(&jets, &TIMES).unwrap()
}

/// A first-order jet of `value` with gradient `gradient`.
fn jet(value: f64, gradient: Vec<f64>) -> Jet3 {
    let m = gradient.len();
    Jet3 {
        m,
        v: value,
        g: gradient,
        h: vec![0.0; m * m],
        t: vec![0.0; m * m * m],
    }
}

/// The oracle's Fisher information of the linearized marginal law at the subject's mode `eta`,
/// in `(ln KA, ln K, ln SW, ln SE, c)` (see the module documentation); with `omega` zero, the law
/// is the records' own and `c` carries nothing.
fn oracle_marginal_fisher(eta: f64, omega: f64, y: &[f64]) -> Vec<Vec<f64>> {
    let law = oracle_law(eta);
    let k = law.mean.len();
    let jacobian: Vec<f64> = law.mean.iter().map(|mean| mean.g[1]).collect();
    let mean = law
        .mean
        .iter()
        .map(|mean| {
            let mut gradient = mean.g.clone();
            gradient.push(0.0);
            jet(mean.v, gradient)
        })
        .collect();
    let covariance = (0..k)
        .map(|r| {
            (0..k)
                .map(|c| {
                    let entry = &law.covariance[r][c];
                    let spread = jacobian[r] * omega * jacobian[c];
                    let mut gradient = entry.g.clone();
                    gradient.push(2.0 * spread);
                    jet(entry.v + spread, gradient)
                })
                .collect()
        })
        .collect();
    evaluate(&JointGaussianJets { mean, covariance }, y)
        .unwrap()
        .fisher_information
}

fn add(target: &mut [Vec<f64>], source: &[Vec<f64>], rows: std::ops::Range<usize>) {
    for (i, a) in rows.clone().enumerate() {
        for (j, b) in rows.clone().enumerate() {
            target[i][j] += source[a][b];
        }
    }
}

/// The largest distance of `actual` from `oracle`, relative to the oracle block's largest entry.
fn distance(actual: &[Vec<f64>], oracle: &[Vec<f64>]) -> f64 {
    let scale = oracle
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    actual
        .iter()
        .flatten()
        .zip(oracle.iter().flatten())
        .map(|(a, o)| (a - o).abs() / scale)
        .fold(0.0, f64::max)
}

fn block(matrix: &[Vec<f64>], rows: std::ops::Range<usize>) -> Vec<Vec<f64>> {
    matrix[rows.clone()]
        .iter()
        .map(|row| row[rows.clone()].to_vec())
        .collect()
}

fn subject_mode(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> f64 {
    mantra_engine::evaluate_subject(plan, subject, &RuntimePolicy::default())
        .unwrap()
        .eta[0]
}

/// With a random effect: the metric `rtr` assembles (`[fixed; omega; residual]`) has the oracle's
/// conditional Fisher information at eta = 0 as its fixed block, and the oracle's linearized
/// marginal information at each subject's mode as its Omega and residual blocks; the uncertainty
/// operator's fixed block is the marginal law's. Both routes give the fixed block. Every block is
/// far from what independent records (`V = R + J Omega J'`) or a fixed block blind to the
/// covariance would give, so the comparison can fail.
#[test]
fn the_rtr_metric_is_the_oracle_fisher_information_with_a_random_effect() {
    let plan = plan(true);
    let population = population();
    let policy = RuntimePolicy::default();
    let (metric, _) = crate::rbfgs::assemble_metric_values(
        &plan,
        &population,
        &policy,
        &FitConfig::default(),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(metric.len(), 5, "[3 fixed; 1 omega; 1 residual]");
    let mut conditional = vec![vec![0.0; 3]; 3];
    let mut marginal = vec![vec![0.0; 5]; 5];
    let mut independent_residual = 0.0;
    for (subject, y) in population.subjects.iter().zip(&VALUES) {
        let at_zero = evaluate(&oracle_law(0.0), y).unwrap().fisher_information;
        add(&mut conditional, &at_zero, 0..3);
        let eta = subject_mode(&plan, subject);
        let fisher = oracle_marginal_fisher(eta, OMEGA, y);
        add(&mut marginal, &fisher, 0..5);
        // The wrong law: records independent given eta, `V = R + J Omega J'`.
        let law = oracle_law(eta);
        let r = POINT[3] * POINT[3];
        let jacobian: Vec<f64> = law.mean.iter().map(|mean| mean.g[1]).collect();
        let k = jacobian.len();
        let v: Vec<Vec<f64>> = (0..k)
            .map(|a| {
                (0..k)
                    .map(|b| jacobian[a] * OMEGA * jacobian[b] + if a == b { r } else { 0.0 })
                    .collect()
            })
            .collect();
        let inverse = mantra_engine::prior_whitening::inverse_from_cholesky(
            &mantra_model::cholesky(&v).unwrap(),
        )
        .unwrap();
        // dR/d ln SE = 2 r I, so 1/2 tr(V^-1 dR V^-1 dR) = 2 r^2 tr(V^-1 V^-1).
        independent_residual += 2.0
            * r
            * r
            * (0..k)
                .map(|a| (0..k).map(|b| inverse[a][b] * inverse[b][a]).sum::<f64>())
                .sum::<f64>();
    }
    let fixed_distance = distance(&block(&metric, 0..3), &conditional);
    let omega_distance = distance(&[vec![metric[3][3]]], &[vec![marginal[4][4]]]);
    let residual_distance = distance(&[vec![metric[4][4]]], &[vec![marginal[3][3]]]);
    eprintln!(
        "fixed {fixed_distance:e}, omega {omega_distance:e} ({} against {}), residual \
         {residual_distance:e} ({} against {}; independent records {independent_residual})",
        metric[3][3], marginal[4][4], metric[4][4], marginal[3][3]
    );
    assert!(fixed_distance < 1e-8, "fixed block {fixed_distance:e}");
    assert!(omega_distance < 1e-8, "Omega block {omega_distance:e}");
    assert!(
        residual_distance < 1e-8,
        "residual block {residual_distance:e}"
    );
    // No cross block: the metric is the reduced (block-diagonal) information.
    for (i, j) in [(0, 3), (0, 4), (2, 4), (3, 4)] {
        assert_eq!(metric[i][j], 0.0);
    }
    // The comparison can fail: independent records' residual information is far from it, and
    // the process-noise coordinate (SW) is informed only through the covariance.
    assert!((independent_residual - marginal[3][3]).abs() / marginal[3][3] > 0.05);
    let law = oracle_law(0.0);
    assert!(law.mean.iter().all(|mean| mean.g[2] == 0.0));
    assert!(conditional[2][2] > 1.0);

    // The other route gives the same fixed block.
    let joint = RuntimePolicy {
        sde_information_route: KalmanInformationRoute::JointCovariance,
        ..RuntimePolicy::default()
    };
    let (by_joint, _) = crate::rbfgs::assemble_metric_values(
        &plan,
        &population,
        &joint,
        &FitConfig::default(),
        None,
        None,
        None,
    )
    .unwrap();
    assert!(distance(&block(&by_joint, 0..3), &conditional) < 1e-8);

    // The uncertainty operator's fixed block is the linearized marginal law's (issue #330).
    let blocks = mantra_information::kalman_information::linearized_marginal_blocks(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap();
    let marginal_fixed = block(&marginal, 0..3);
    let uncertainty_distance = distance(&blocks.fixed, &marginal_fixed);
    eprintln!(
        "uncertainty fixed block {uncertainty_distance:e}; K: conditional {} marginal {}",
        conditional[1][1], marginal_fixed[1][1]
    );
    assert!(uncertainty_distance < 1e-8, "{uncertainty_distance:e}");
    // It carries the random effect's variance: K is informed less than conditionally.
    assert!(marginal_fixed[1][1] < 0.5 * conditional[1][1]);
}

/// Without a random effect the metric is the records' exact Fisher information itself, its fixed
/// and residual blocks the oracle's, and the uncertainty operator's fixed block the same.
#[test]
fn the_rtr_metric_is_the_oracle_fisher_information_without_a_random_effect() {
    let plan = plan(false);
    let population = population();
    let policy = RuntimePolicy::default();
    let (metric, _) = crate::rbfgs::assemble_metric_values(
        &plan,
        &population,
        &policy,
        &FitConfig::default(),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(metric.len(), 4, "[3 fixed; 1 residual]");
    let mut oracle = vec![vec![0.0; 4]; 4];
    for y in &VALUES {
        add(
            &mut oracle,
            &evaluate(&oracle_law(0.0), y).unwrap().fisher_information,
            0..4,
        );
    }
    let fixed_distance = distance(&block(&metric, 0..3), &block(&oracle, 0..3));
    let residual_distance = distance(&[vec![metric[3][3]]], &[vec![oracle[3][3]]]);
    eprintln!("no random effect: fixed {fixed_distance:e}, residual {residual_distance:e}");
    assert!(fixed_distance < 1e-8 && residual_distance < 1e-8);
    let blocks = mantra_information::kalman_information::linearized_marginal_blocks(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap();
    assert!(distance(&blocks.fixed, &block(&oracle, 0..3)) < 1e-8);
    assert!(blocks.omega.is_empty());
}

/// The metric is assembled from the law alone: the same bits on one thread and on four, and no
/// Monte Carlo assembly is counted.
#[test]
fn the_kalman_metric_is_bitwise_thread_invariant_and_simulates_nothing() {
    let plan = plan(true);
    let population = population();
    let metric = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        crate::rbfgs::assemble_metric_values(
            &plan,
            &population,
            &policy,
            &FitConfig::default(),
            None,
            None,
            None,
        )
        .unwrap()
        .0
    };
    let before = crate::metric_blocks::MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    let (one, four) = (metric(1), metric(4));
    let after = crate::metric_blocks::MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    assert_eq!(before, after);
    for (a, b) in one.iter().flatten().zip(four.iter().flatten()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
